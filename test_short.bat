@echo off
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_DIAG=1
REM FNX_TRACE off in normal runs (diagnostics only)
bin\fnx_fwd.exe "%S1%" "%S2%" --max-ctx 4096 > logs\test53.txt 2>&1
echo [short test] fnx_fwd exit=%ERRORLEVEL%