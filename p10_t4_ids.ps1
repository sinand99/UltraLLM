# P10-T4 gate: compare greedy ids from the top1-ON / top1-OFF runs against
# the known-good p10d2 string, and prove the one-time device-vs-host
# self-check never fired. Exit 1 on any failure.
# The runs emit --greedy 32; the gold string is 16 tokens, so GATE1a is a
# PREFIX test (first 16 ids). GATE1b compares the full strings.
$gold = '1596 1144 4087 1156 579 3296 13 2570 3766 11173 13753 18922 25 328 760 17593'

function GetIds($f) {
  if (-not (Test-Path -LiteralPath $f)) { Write-Host "MISSING $f"; return $null }
  $l = Select-String -Path $f -Pattern 'greedy ids:' | Select-Object -First 1
  if (-not $l) { Write-Host "NO 'greedy ids:' LINE IN $f"; return $null }
  ($l.Line -replace '.*greedy ids: ','').Trim()
}

$a = GetIds 'logs\p10_t4_on.txt'
$b = GetIds 'logs\p10_t4_off.txt'
$ok = $true
if ($null -eq $a -or $null -eq $b) { Write-Host '*** GATE1 FAIL: missing ids line'; exit 1 }
$ap = ($a -split '\s+' | Select-Object -First ($gold -split '\s+').Count) -join ' '
if ($ap -ne $gold) {
  Write-Host '*** GATE1a FAIL: ids (top1 ON) differ from the p10d2 gold string'
  Write-Host "    got (first 16): $ap"
  Write-Host "    gold:           $gold"
  $ok = $false
} else { Write-Host 'GATE1a ids top1 ON == p10d2 gold: PASS' }
if ($b -ne $a) {
  Write-Host '*** GATE1b FAIL: ids (top1 OFF) differ from top1 ON - device argmax changed the answer'
  Write-Host "    on : $a"
  Write-Host "    off: $b"
  $ok = $false
} else { Write-Host 'GATE1b ids top1 ON == top1 OFF: PASS' }
if (Select-String -Path 'logs\p10_t4_on.txt' -Pattern 'top1 self-check' -Quiet) {
  Write-Host '*** GATE2 FAIL: "top1 self-check" logged - device id != host id, path auto-disabled'
  $ok = $false
} else { Write-Host 'GATE2 no top1 self-check line: PASS' }
if ($ok) { exit 0 } else { exit 1 }
