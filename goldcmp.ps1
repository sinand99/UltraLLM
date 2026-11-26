param([Parameter(Mandatory=$true)][string]$A,   # reference, e.g. Strata gold
      [Parameter(Mandatory=$true)][string]$B)   # test, e.g. llama.cpp gold
$Inv=[Globalization.CultureInfo]::InvariantCulture
function Read-Gold([string]$p){
  $h=@{}
  foreach($ln in [IO.File]::ReadAllLines($p)){
    $t=$ln.TrimStart()
    if($t.Length -eq 0 -or $t[0] -eq '#'){continue}
    $i=$t.IndexOf("`t"); if($i -lt 0){continue}
    $lps=$t.Substring(0,$i).Replace(',','.')
    $key=(($t.Substring($i+1) -split '[,\s]+' | Where-Object {$_ -ne ''}) -join ',')
    $h[$key]=[double]::Parse($lps,$Inv)
  }
  return $h
}
$ga=Read-Gold $A; $gb=Read-Gold $B
$common=@($ga.Keys | Where-Object { $gb.ContainsKey($_) })
if($common.Count -lt 2){ throw "only $($common.Count) common tokens" }
$se=0.0;$kl=0.0;$mass=0.0
foreach($k in $common){
  $d=$gb[$k]-$ga[$k]; $se+=$d*$d
  $pa=[Math]::Exp($ga[$k]); $mass+=$pa; $kl+=$pa*($ga[$k]-$gb[$k])
}
$aTop=($ga.GetEnumerator()|Sort-Object Value -Descending|Select-Object -First 1).Key
$bTop=($gb.GetEnumerator()|Sort-Object Value -Descending|Select-Object -First 1).Key
Write-Host ("A={0} entries={1}" -f (Split-Path $A -Leaf),$ga.Count)
Write-Host ("B={0} entries={1}" -f (Split-Path $B -Leaf),$gb.Count)
Write-Host ("common={0}  overlap={0}/{1}" -f $common.Count,$ga.Count)
Write-Host ("top1 A={0}  B={1}  -> {2}" -f $aTop,$bTop,$(if($aTop -eq $bTop){'MATCH'}else{'MISMATCH'}))
Write-Host ("RMS(common) = {0:F6}" -f [Math]::Sqrt($se/$common.Count))
Write-Host ("KL(A||B)    = {0:F6} over {1:P4} mass" -f $kl,$mass)