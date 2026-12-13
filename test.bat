cd /d D:\dev\proj\personal\UltraLLM
set FNX_DIAG=1

set FNX_POOL_SPIN=0
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --max-ctx 4096 > logs\spin0.txt 2>&1

set FNX_POOL_SPIN=2000
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --max-ctx 4096 > logs\spin2000.txt 2>&1

set FNX_POOL_SPIN=20000
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --max-ctx 4096 > logs\spin20000.txt 2>&1

set FNX_POOL_SPIN=200000
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 32 --max-ctx 4096 > logs\spin200000.txt 2>&1

set FNX_POOL_SPIN=
set FNX_DIAG=
cd /d D:\dev\proj\personal\UltraLLM
findstr /C:"slow wake" logs\spin0.txt logs\spin2000.txt logs\spin20000.txt logs\spin200000.txt
findstr /C:"autotune" logs\spin0.txt logs\spin2000.txt logs\spin20000.txt logs\spin200000.txt
find /C "slow wake" logs\spin0.txt logs\spin2000.txt logs\spin20000.txt logs\spin200000.txt
pause