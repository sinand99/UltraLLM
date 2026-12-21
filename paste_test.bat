@echo off
>  "%TEMP%\ap_resume_test2.ps1" echo Add-Type -AssemblyName System.Windows.Forms
>> "%TEMP%\ap_resume_test2.ps1" echo Add-Type -Namespace APM -Name Win -MemberDefinition '[System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, System.IntPtr l); public delegate bool EnumProc(System.IntPtr h, System.IntPtr l); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern int GetWindowText(System.IntPtr h, System.Text.StringBuilder s, int n); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool SetForegroundWindow(System.IntPtr h); [System.Runtime.InteropServices.DllImport("user32.dll")] public static extern bool IsWindowVisible(System.IntPtr h);'
>> "%TEMP%\ap_resume_test2.ps1" echo $h = [System.IntPtr]::Zero
>> "%TEMP%\ap_resume_test2.ps1" echo [void][APM.Win]::EnumWindows( { param($w,$l) $sb = New-Object System.Text.StringBuilder 512; [void][APM.Win]::GetWindowText($w,$sb,512); $t = $sb.ToString(); if ([APM.Win]::IsWindowVisible($w) -and ( ($t.Length -gt 0 -and $t[0] -eq [char]0x03C0) -or ($t.Length -gt 2 -and ($t[0] -eq 'p' -or $t[0] -eq 'P') -and $t[2] -eq [char]0x3F) )) { $script:h = $w; return $false }; return $true }, [System.IntPtr]::Zero )
>> "%TEMP%\ap_resume_test2.ps1" echo if ($h -eq [System.IntPtr]::Zero) { Write-Output 'autopilot: OMP (pi) window NOT found - paste manually to resume'; exit 1 }
>> "%TEMP%\ap_resume_test2.ps1" echo Set-Clipboard -Value 'Latest test complete. Read the logs and continue.'
>> "%TEMP%\ap_resume_test2.ps1" echo [void][APM.Win]::SetForegroundWindow($h); Start-Sleep -Seconds 2
>> "%TEMP%\ap_resume_test2.ps1" echo [System.Windows.Forms.SendKeys]::SendWait('^^v'); Start-Sleep -Seconds 1
>> "%TEMP%\ap_resume_test2.ps1" echo [System.Windows.Forms.SendKeys]::SendWait('{ENTER}')
>> "%TEMP%\ap_resume_test2.ps1" echo Write-Output 'autopilot: session resumed'
powershell -NoProfile -ExecutionPolicy Bypass -File "%TEMP%\ap_resume_test2.ps1"
