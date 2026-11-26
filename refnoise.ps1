param([Parameter(Mandatory=$true)][string]$A,[Parameter(Mandatory=$true)][string]$B)
$inv=[System.Globalization.CultureInfo]::InvariantCulture
function Top0([string]$p){
  $j=Get-Content -Raw -LiteralPath $p|ConvertFrom-Json
  $arr=$null
  foreach($pr in $j.choices[0].logprobs.PSObject.Properties){
    $v=$pr.Value
    if($v -is [System.Array] -and $v.Count -gt 0 -and ($v[0].PSObject.Properties.Name -contains 'top_logprobs')){$arr=$v;break}
  }
  if(-not $arr){throw "no per-position array in $p"}
  $h=@{}
  foreach($e in $arr[0].top_logprobs){ if($e.bytes){ $h[($e.bytes -join ',')]=[double]$e.logprob } }
  return @{map=$h;prompt=[int]$j.usage.prompt_tokens;n=$arr[0].top_logprobs.Count}
}
$ha=(Get-FileHash -LiteralPath $A -Algorithm SHA256).Hash
$hb=(Get-FileHash -LiteralPath $B -Algorithm SHA256).Hash
if($ha -eq $hb){Write-Host "INVALID: A and B are the same file content"; exit 3}
$ja=Get-Content -Raw -LiteralPath $A|ConvertFrom-Json
$jb=Get-Content -Raw -LiteralPath $B|ConvertFrom-Json
if($ja.id -eq $jb.id){Write-Host ("INVALID: same response id {0}" -f $ja.id); exit 3}
$x=Top0 $A; $y=Top0 $B
Write-Host ([string]::Format($inv,"A prompt={0} n={1}   B prompt={2} n={3}",$x.prompt,$x.n,$y.prompt,$y.n))
if($x.prompt -ne $y.prompt){Write-Host "INVALID: different prompt lengths"; exit 2}
$common=@($x.map.Keys | Where-Object { $y.map.ContainsKey($_) })
$se=0.0;$kl=0.0;$mass=0.0
foreach($k in $common){
  $a=[double]$x.map[$k]; $b=[double]$y.map[$k]; $d=$a-$b
  $se+=$d*$d; $pg=[Math]::Exp($b); $mass+=$pg; $kl+=$pg*($b-$a)
  Write-Host ([string]::Format($inv,"  {0,-22} A={1,10:F6} B={2,10:F6} d={3,9:F5}",$k,$a,$b,$d))
}
if($common.Count -gt 0){
  Write-Host ([string]::Format($inv,"RMS over {0} = {1:F6}",$common.Count,[Math]::Sqrt($se/$common.Count)))
  Write-Host ([string]::Format($inv,"KL(B||A) = {0:F6} over {1:F4}% mass",$kl,$mass*100))
}