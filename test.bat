cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long_prompt_ids.txt --synth-cost --max-ctx 4096 --chunk 512 > logs\verifygpu.txt 2>&1
set FNX_DIAG=
findstr /C:"synth-cost" /C:"step dense=" /C:"moe lend" /C:"borrow failed" logs\verifygpu.txt
pause