cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --ids-file probe_long\long32k_ids.txt --greedy 8 --max-ctx 34816 > logs\ctx34k.txt 2>&1
set FNX_DIAG=
findstr /C:"fa2: maxT" /C:"after moe_down_init" /C:"QSA KV:" /C:"SPARSE" /C:"STAGED" /C:"illegal" /C:"refused" /C:"fell back" /C:"greedy ids" logs\ctx34k.txt
findstr /C:"qsa att" logs\ctx34k.txt
pause