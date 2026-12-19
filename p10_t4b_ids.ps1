# P10 T4b: classify the bisect-run ids against the two known 16-token
# strings. The run uses --greedy 32, so this compares the FIRST 16 ids.
param([Parameter(Mandatory=$true)][string]$Log)
$ErrorActionPreference = 'Stop'
$GOLD  = '1596 1144 4087 1156 579 3296 13 2570 3766 11173 13753 18922 25 328 760 17593'
$DRIFT = '760 1156 369 9859 264 4145 3296 3018 383 279 1414 13 561 1414 18253 5134'
$l = Select-String -Path $Log -Pattern 'greedy ids:' | Select-Object -First 1
if (-not $l) { Write-Host 'GATEb FAIL: no greedy ids line in' $Log; exit 1 }
$ids = ($l.Line -replace '.*greedy ids: ','').Trim() -split '\s+'
$pre = ($ids | Select-Object -First 16) -join ' '
Write-Host ("got (first 16): " + $pre)
if ($ids.Count -ge 16) { Write-Host ("got (full):     " + ($ids -join ' ')) }
if ($pre -eq $GOLD)  { Write-Host 'GATEb: ids == p10d2 GOLD prefix -> the T2 autotune R>1 paths caused the drift'; exit 0 }
if ($pre -eq $DRIFT) { Write-Host 'GATEb: ids == the drifted p10_t4 prefix -> R is NOT the cause'; exit 1 }
Write-Host 'GATEb: ids match NEITHER known prefix -> third state, inspect the log'
exit 1
