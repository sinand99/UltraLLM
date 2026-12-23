@echo off
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
set FNX_FORCE_IDS=1596 1144 4087 1156 579 3296 13 2570 3766 11173 18922 13753 13 15380 25 328
set FNX_GRAPH_K=3
REM FNX_TRACE off in normal runs (diagnostics only)
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 --ids-file probe_long\long_prompt_ids.txt > logs\test53.txt 2>&1
echo [long test] fnx_fwd exit=%ERRORLEVEL%