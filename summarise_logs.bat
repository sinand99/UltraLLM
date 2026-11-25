:: ============================================================
:: STEP 1 - find where the engine actually writes its logs
:: ============================================================
dir /s /b D:\dev\proj\personal\UltraLLM\fnx_infer_2026*.log

:: ============================================================
:: STEP 2 - open an editor and paste the script from the next
::          code block into it, then save and close.
:: ============================================================
notepad D:\dev\proj\personal\UltraLLM\logs\fnxruns\summarise.ps1

:: ============================================================
:: STEP 3 - run it. Output goes to the console AND to a file.
:: ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File D:\dev\proj\personal\UltraLLM\logs\fnxruns\summarise.ps1 > D:\dev\proj\personal\UltraLLM\logs\fnxruns\summary.txt 2>&1
type D:\dev\proj\personal\UltraLLM\logs\fnxruns\summary.txt