cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1
set FNX_GRP_EVENTS=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 8 --max-ctx 4096 --chunk 512 > logs\grpev2.txt 2>&1
set FNX_GRP_EVENTS=
set FNX_DIAG=
findstr /C:"grp GPU" /C:"grp ms" logs\grpev2.txt
pause