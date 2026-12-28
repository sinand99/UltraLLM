@echo off
rem ============================================================
rem Autopilot mode: run one test bat unattended, then restart
rem Strata and resume the agent session in the OMP terminal.
rem Usage:  autopilot.bat <test.bat>   (first argument only)
rem The test bat is run with its full path; it must be a plain
rem set-env + exe bat (like p11d*.bat).
rem ============================================================
setlocal
if "%~1"=="" (echo usage: autopilot.bat test.bat & exit /b 2)

set APKILL=%TEMP%\ap_kill.ps1
set APRESUME=%TEMP%\ap_resume.ps1

echo [autopilot] 1. closing the old Strata window + killing strata.exe + tools ...
rem WM_CLOSE on the Strata window ONLY. NEVER Stop-Process its owner pid:
rem the window host process also owns the OMP terminal - killing it closed
rem every terminal window, including the agent session.
>  "%APKILL%" echo Add-Type -Namespace APK -Name W -MemberDefinition '[System.Runtime.InteropServices.DllImport("user32.dll", CharSet=System.Runtime.InteropServices.CharSet.Unicode)] public static extern System.IntPtr FindWindow(string cls, string title); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool PostMessage(System.IntPtr h, uint msg, System.IntPtr w, System.IntPtr l);'
>> "%APKILL%" echo $hwnd = [APK.W]::FindWindow([NullString]::Value, 'Strata IQ3_S'); if ($hwnd -ne [System.IntPtr]::Zero) { [void][APK.W]::PostMessage($hwnd, 0x0010, [System.IntPtr]::Zero, [System.IntPtr]::Zero) }
>> "%APKILL%" echo Get-Process strata,ultrallm,fnx_fwd,fnx_infer,fnx_bench,fnx_spec,fnx_vtest,fnx_qtest,fnx_ktest -ErrorAction SilentlyContinue ^| ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
>> "%APKILL%" echo Get-CimInstance Win32_Process -Filter "Name='python.exe'" ^| Where-Object { $_.CommandLine -match 'server\.py' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
powershell -NoProfile -ExecutionPolicy Bypass -File "%APKILL%" >nul 2>nul

echo [autopilot] 2. waiting 5 s for RAM/VRAM unload ...
ping -n 6 127.0.0.1 >nul

rem A hung engine must NEVER stall the loop: run the test bat under a hard
rem deadline (default 60 s, override with AP_TO before invoking).
rem On timeout the engine AND the test cmd tree are killed, then we continue.
rem 2026-12-28: 180 -> 60. A healthy short test finishes in 20-30 s; a hang
rem must be killed fast (60 s covers startup + 53-token test with margin).
if "%AP_TO%"=="" set AP_TO=60
echo [autopilot] 3. running %~nx1 (AP_TO=%AP_TO% s) ...
powershell -NoProfile -Command "$p=Start-Process cmd -ArgumentList '/c','\"%~f1\"' -PassThru -NoNewWindow; if(-not $p.WaitForExit(%AP_TO%*1000)){ Write-Output '[autopilot] TEST TIMEOUT after %AP_TO% s - killing engine + test tree'; taskkill /F /IM fnx_infer.exe /T 2>$null; taskkill /F /IM fnx_bench.exe /T 2>$null; taskkill /F /IM fnx_spec.exe /T 2>$null; taskkill /F /T /PID $p.Id 2>$null; foreach($exe in 'fnx_fwd.exe','ultrallm.exe'){ for($i=1;$i -le 3;$i++){ Write-Output ('[autopilot]   kill attempt ' + $i + ' for ' + $exe); taskkill /F /IM $exe /T 2>$null; if(-not (Get-Process ($exe -replace '\.exe$','') -ErrorAction SilentlyContinue)){ break }; Start-Sleep -Seconds 3 } }; Start-Sleep -Seconds 2; exit 124 }; exit $p.ExitCode"
echo [autopilot]    test bat exit code: %ERRORLEVEL%

rem Two engines at once kill this box: NEVER start Strata while the test
rem engine lives. Block here until fnx_fwd/ultrallm are really gone.
echo [autopilot] 3b. waiting for the test engine to die ...
powershell -NoProfile -Command "for($i=1;$i -le 20;$i++){ if(-not (Get-Process fnx_fwd,ultrallm -ErrorAction SilentlyContinue)){ exit 0 }; Write-Output ('[autopilot]   engine still alive (' + $i + '/20) - taskkill again'); taskkill /F /IM fnx_fwd.exe /T 2>$null; taskkill /F /IM ultrallm.exe /T 2>$null; Start-Sleep -Seconds 3 }; exit 1"
if errorlevel 1 (echo [autopilot] ENGINE STILL ALIVE after 60 s - NOT starting Strata. & exit /b 4)

echo [autopilot] 4. waiting 5 s for RAM/VRAM unload ...
ping -n 6 127.0.0.1 >nul

echo [autopilot] 5. starting Strata: G:\AI\Text\Apps\Strata\run-iq3_s.bat ...
start "Strata IQ3_S" "G:\AI\Text\Apps\Strata\run-iq3_s.bat"

echo [autopilot] 7. waiting for Strata on http://127.0.0.1:8080 ...
set STRATA_UP=0
for /l %%i in (1,1,90) do (
  curl -s -m 2 -o nul http://127.0.0.1:8080/ >nul 2>nul && set STRATA_UP=1 && goto strata_up
  ping -n 3 127.0.0.1 >nul
)
:strata_up
if "%STRATA_UP%"=="0" (echo [autopilot]    STRATA NOT ANSWERING on 8080 after 180 s & exit /b 3)
echo [autopilot]    Strata is up on 8080

echo [autopilot] 8. resuming the agent session (paste + Enter into the OMP window) ...
>  "%APRESUME%" echo Add-Type -AssemblyName System.Windows.Forms
>> "%APRESUME%" echo Add-Type -Namespace APM -Name Win -MemberDefinition '[System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, System.IntPtr l); public delegate bool EnumProc(System.IntPtr h, System.IntPtr l); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern int GetWindowText(System.IntPtr h, System.Text.StringBuilder s, int n); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool SetForegroundWindow(System.IntPtr h); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool IsWindowVisible(System.IntPtr h);'
>> "%APRESUME%" echo $h = [System.IntPtr]::Zero
>> "%APRESUME%" echo [void][APM.Win]::EnumWindows( { param($w,$l) $sb = New-Object System.Text.StringBuilder 512; [void][APM.Win]::GetWindowText($w,$sb,512); $t = $sb.ToString(); if ([APM.Win]::IsWindowVisible($w) -and ( ($t.Length -gt 0 -and $t[0] -eq [char]0x03C0) -or ($t.Length -gt 2 -and ($t[0] -eq 'p' -or $t[0] -eq 'P') -and $t[2] -eq [char]0x3F) )) { $script:h = $w; return $false }; return $true }, [System.IntPtr]::Zero )
>> "%APRESUME%" echo if ($h -eq [System.IntPtr]::Zero) { Write-Output 'autopilot: OMP (pi) window NOT found - paste manually to resume'; exit 1 }
>> "%APRESUME%" echo Set-Clipboard -Value 'Latest test complete. Read the logs and continue.'
>> "%APRESUME%" echo [void][APM.Win]::SetForegroundWindow($h); Start-Sleep -Seconds 2
>> "%APRESUME%" echo [System.Windows.Forms.SendKeys]::SendWait('^^v'); Start-Sleep -Seconds 1
>> "%APRESUME%" echo [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')
>> "%APRESUME%" echo Write-Output 'autopilot: session resumed'
powershell -NoProfile -ExecutionPolicy Bypass -File "%APRESUME%"

echo [autopilot] done.
