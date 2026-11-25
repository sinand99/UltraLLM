:: STEP 1 - rebuild
cd /d D:\dev\proj\personal\UltraLLM
msbuild fnx.sln /p:Configuration=Release /p:Platform=x64 /m

:: STEP 2 - lock OFF permanently, everything else unchanged
cd /d D:\dev\proj\personal\UltraLLM\logs\fnxruns
set FNX_ARENA_LOCK=0
set FNX_ARENA_LOCK_GIB=0
set FNX_HOT_GIB=1
set FNX_MOE_GPU=1

:: STEP 3 - start a CPU/frequency capture in a SECOND console FIRST.
::          Open another x64 Native Tools prompt and run:
::   typeperf "\System\Processor Queue Length" "\System\Context Switches/sec" "\Processor Information(_Total)\Processor Frequency" -si 1 -sc 240 -f CSV -o D:\dev\proj\personal\UltraLLM\logs\fnxruns\cpu.csv

:: STEP 4 - back in the FIRST console, run 4 arms alternately.
set EXE=D:\dev\proj\personal\UltraLLM\bin\fnx_infer.exe
set M1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set M2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

"%EXE%" "%M1%" "%M2%" --threads 11 > C1.out.txt 2>&1
timeout /t 25 /nobreak >nul
"%EXE%" "%M1%" "%M2%" --threads 11 > C2.out.txt 2>&1
timeout /t 25 /nobreak >nul
"%EXE%" "%M1%" "%M2%" --threads 11 > C3.out.txt 2>&1
timeout /t 25 /nobreak >nul
"%EXE%" "%M1%" "%M2%" --threads 11 > C4.out.txt 2>&1

:: STEP 5 - check the new field is present (expect 33 per run = 132)
findstr /C:"cpu=" fnx_infer_*.log | find /c "cpu="