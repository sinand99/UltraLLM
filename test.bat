cd /d D:\dev\proj\personal\UltraLLM
findstr /N /C:"wg_smem_bytes" /C:"mc_stage_wanted" /C:"FNX_MC_STAGE" /C:"s_g64" /C:"stab" src\cuda\gemv_quant.cu
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
set FNX_GRP_EVENTS=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\revert.txt 2>&1
set FNX_GRP_EVENTS=
set FNX_DIAG=
findstr /C:"grp GPU" /C:"greedy ids" logs\revert.txt
pause