:: ============================================================
:: STEP 1 - go to the repo root (the folder with the .sln)
:: ============================================================
cd /d D:\dev\proj\personal\UltraLLM

:: ============================================================
:: STEP 2 - rebuild Release x64 (forward.cpp is shared by
::          fnx_infer and fnx_fwd, so build the whole solution)
::          If you build in the VS IDE instead: Release | x64,
::          Rebuild Solution, then skip this line.
:: ============================================================
msbuild fnx.sln /p:Configuration=Release /p:Platform=x64 /m

:: ============================================================
:: STEP 3 - paths. EDIT EXE and the repo path above.
::          M1/M2 are your real shard paths.
:: ============================================================
set EXE=D:\dev\proj\personal\UltraLLM\bin\fnx_infer.exe
set M1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set M2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set OUT=D:\dev\proj\personal\UltraLLM\logs\fnxruns
if not exist "%OUT%" mkdir "%OUT%"

:: ============================================================
:: STEP 4 - settings IDENTICAL in every arm.
::          ARGS: put here EXACTLY the arguments you used for
::          the 194408 / 194513 / 194602 runs (threads, token
::          count, etc). They must not change between arms.
:: ============================================================
set ARGS=--threads 11 > run_lock.txt 2>&1
set FNX_HOT_GIB=1
set FNX_MOE_GPU=1
set FNX_ARENA_PIN_GIB=0
set FNX_CUDA_GRAPH=0
set FNX_PINNED_XY=0
set FNX_ARENA_LOCK=0
set FNX_ARENA_LOCK_GIB=0

:: ============================================================
:: STEP 5 - work in the output folder so the engine's own
::          fnx_infer_*.log lands next to the stdout captures.
::          Close the browser and anything else using RAM/VRAM.
:: ============================================================
cd /d "%OUT%"

:: ============================================================
:: STEP 6 - RAM gate. Run this before EVERY arm.
::          Wait until it prints >= 57 GB. The previous process
::          needs time to give 48 GiB back; starting early is
::          what made 194602 a degraded process.
:: ============================================================
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM A1 - lock OFF
:: ============================================================
set FNX_ARENA_LOCK=0
"%EXE%" "%M1%" "%M2%" %ARGS% > A1.out.txt 2>&1
timeout /t 25 /nobreak >nul
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM B1 - lock 6 GiB
:: ============================================================
set FNX_ARENA_LOCK=1
set FNX_ARENA_LOCK_GIB=6
"%EXE%" "%M1%" "%M2%" %ARGS% > B1.out.txt 2>&1
timeout /t 25 /nobreak >nul
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM B2 - lock 6 GiB  (order reversed from here on, so any
::           monotone drift cancels instead of favouring one arm)
:: ============================================================
"%EXE%" "%M1%" "%M2%" %ARGS% > B2.out.txt 2>&1
timeout /t 25 /nobreak >nul
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM A2 - lock OFF
:: ============================================================
set FNX_ARENA_LOCK=0
set FNX_ARENA_LOCK_GIB=0
"%EXE%" "%M1%" "%M2%" %ARGS% > A2.out.txt 2>&1
timeout /t 25 /nobreak >nul
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM A3 - lock OFF
:: ============================================================
"%EXE%" "%M1%" "%M2%" %ARGS% > A3.out.txt 2>&1
timeout /t 25 /nobreak >nul
powershell -NoProfile -Command "'availPhys {0:N2} GB' -f ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)"

:: ============================================================
:: ARM B3 - lock 6 GiB
:: ============================================================
set FNX_ARENA_LOCK=1
set FNX_ARENA_LOCK_GIB=6
"%EXE%" "%M1%" "%M2%" %ARGS% > B3.out.txt 2>&1

:: ============================================================
:: STEP 7 - VERIFY the runs are comparable before analysing.
::          All six must show the SAME hot-arena GB and experts,
::          and "pageable tail 0.0 MB".
:: ============================================================
findstr /C:"hot arena:" /C:"VirtualLock=" fnx_infer_*.log

:: ============================================================
:: STEP 8 - VERIFY the new diagnostic is present.
::          Expect one "fwd: mem:" line per pass (33 per run:
::          1 prefill + 32 decode steps).
:: ============================================================
findstr /C:"fwd: mem:" fnx_infer_*.log | find /c "fwd: mem:"

:: ============================================================
:: STEP 9 - read wall time and faults side by side, in order.
::          Replace the file name with each of the six logs.
:: ============================================================
findstr /C:"moe plan=" /C:"fwd: mem:" fnx_infer_20261124_XXXXXX.log