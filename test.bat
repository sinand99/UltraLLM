cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
set FNX_MAIN_STREAM=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\ms_off.txt 2>&1
set FNX_MAIN_STREAM=
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\ms_on.txt 2>&1
set FNX_DIAG=
findstr /C:"moe split" /C:"moe cpu traffic" /C:"pcie tier: f=" /C:"faults" /C:"step dense=" /C:"greedy ids" logs\ms_off.txt logs\ms_on.txt
pause