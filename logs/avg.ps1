foreach ($f in 'spin0','spin2000','spin20000','spin200000') {
  $lines = Get-Content "logs\$f.txt" | Where-Object { $_ -match 'step dense=' }
  $wv = @(); $dv = @()
  foreach ($l in $lines) {
    if ($l -match 'wall=([0-9.]+)')  { $wv += [double]$Matches[1] }
    if ($l -match 'dense=([0-9.]+)') { $dv += [double]$Matches[1] }
  }
  if ($wv.Count -gt 1) { $wv = $wv[1..($wv.Count-1)]; $dv = $dv[1..($dv.Count-1)] }
  $wa = ($wv | Measure-Object -Average).Average
  $da = ($dv | Measure-Object -Average).Average
  $sorted = $wv | Sort-Object
  $med = $sorted[[int]($sorted.Count/2)]
  '{0,-12} n={1,3}  wall mean={2,6:N1}  median={3,6:N1}  dense={4,5:N1}  t/s(mean)={5,5:N2}' -f `
    $f, $wv.Count, $wa, $med, $da, (1000/$wa)
}