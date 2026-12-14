cd /d D:\dev\proj\personal\UltraLLM
set FNX_KV_Q8=1
set FNX_KV_ROT=1
set FNX_PARK_SAVE=logs\park_rot.bin
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --cached --max-ctx 4096 --chunk 0 --ids-file probe_long\long_prompt_ids.txt --tf-file probe_long\llamacpp_long_tf.tsv > logs\pk_save.txt 2>&1
set FNX_PARK_SAVE=
set FNX_KV_ROT=
set FNX_PARK_LOAD=logs\park_rot.bin
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --cached --max-ctx 4096 --chunk 0 --ids-file probe_long\long_prompt_ids.txt --tf-file probe_long\llamacpp_long_tf.tsv > logs\pk_bad.txt 2>&1
set FNX_KV_ROT=1
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --cached --max-ctx 4096 --chunk 0 --ids-file probe_long\long_prompt_ids.txt --tf-file probe_long\llamacpp_long_tf.tsv > logs\pk_good.txt 2>&1
set FNX_PARK_LOAD=
set FNX_KV_ROT=
set FNX_KV_Q8=
findstr /C:"park save" /C:"park load" /C:"rotation MISMATCH" /C:"park_save:" logs\pk_save.txt logs\pk_bad.txt logs\pk_good.txt
pause