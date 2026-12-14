foreach ($f in 'f_auto2','hot3','hot4') {
  $lines = Get-Content "logs\$f.txt"
  $w = @(); $moe = @()
  $pend = $null
  foreach ($l in $lines) {
    if ($l -match 'step dense=.*wall=([0-9.]+)') { $w += [double]$Matches[1] }
    if ($l -match 'sub ms: moe A=([0-9.]+) B=([0-9.]+) reduce=([0-9.]+)') {
      $pend = [double]$Matches[1] + [double]$Matches[2]
    }
    if ($pend -ne $null -and $l -match 'sub ms: moe plan=.*wait=([0-9.]+)') {
      $moe += $pend + [double]$Matches[1]; $pend = $null
    }
  }
  if ($w.Count -gt 1) { $w = $w[1..($w.Count-1)] }
  if ($moe.Count -gt 1) { $moe = $moe[1..($moe.Count-1)] }
  $wa = ($w | Measure-Object -Average).Average
  $ma = ($moe | Measure-Object -Average).Average
  '{0,-8} n={1,3} wall={2,6:N1} ms  moe(A+B+wait)={3,6:N1} ms  t/s={4,5:N2}' -f `
    $f, $w.Count, $wa, $ma, (1000/$wa)
}
foreach ($f in 'f_auto2','hot3','hot4') {
  $d=@(); $s=@()
  foreach ($l in (Get-Content "logs\$f.txt")) {
    if ($l -match 'step dense=([0-9.]+)') { $d += [double]$Matches[1] }
    if ($l -match 'moe plan=[0-9.]+ submit=([0-9.]+)') { $s += [double]$Matches[1] }
  }
  if ($d.Count -gt 1) { $d=$d[1..($d.Count-1)]; $s=$s[1..($s.Count-1)] }
  '{0,-8} dense={1,5:N1} ms  submit={2,5:N2} ms' -f $f,
    ($d|Measure-Object -Average).Average, ($s|Measure-Object -Average).Average
}