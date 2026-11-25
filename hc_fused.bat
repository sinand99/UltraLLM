cd /d D:\dev\proj\personal\UltraLLM\logs\fnxruns
set EXE=D:\dev\proj\personal\UltraLLM\bin\fnx_infer.exe
set M1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set M2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_ARENA_LOCK=0
set FNX_HOT_GIB=1
set FNX_MOE_GPU=1
set FNX_CORE_PIN=1
set FNX_HOST_CORE=last
set FNX_POOL_SPIN=0
set FNX_ACT_PINNED=1
set FNX_HC_FUSED=1

set FNX_LAND_PINNED=0
"%EXE%" "%M1%" "%M2%" --threads 11 > L0a.out.txt 2>&1
timeout /t 25 /nobreak >nul
set FNX_LAND_PINNED=1
"%EXE%" "%M1%" "%M2%" --threads 11 > L1a.out.txt 2>&1
timeout /t 25 /nobreak >nul
"%EXE%" "%M1%" "%M2%" --threads 11 > L1b.out.txt 2>&1
timeout /t 25 /nobreak >nul
set FNX_LAND_PINNED=0
"%EXE%" "%M1%" "%M2%" --threads 11 > L0b.out.txt 2>&1

findstr /C:"step 31:" L0a.out.txt L1a.out.txt L1b.out.txt L0b.out.txt
powershell -NoProfile -ExecutionPolicy Bypass -File pick.ps1 -Dir D:\dev\proj\personal\UltraLLM\logs -Last 4