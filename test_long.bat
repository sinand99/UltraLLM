@echo off
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
set FNX_TRACE=1
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --greedy 32 --ids-file probe_long\long_prompt_ids.txt > logs\test_3416.txt 2>&1
echo [long test] fnx_fwd exit=%ERRORLEVEL%