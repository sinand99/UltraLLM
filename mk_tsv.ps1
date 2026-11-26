param([string]$Raw="D:\dev\proj\personal\UltraLLM\llamacpp_raw.json",
      [string]$OutDir="D:\dev\proj\personal\UltraLLM")
$Inv=[System.Globalization.CultureInfo]::InvariantCulture
$U8=New-Object System.Text.UTF8Encoding($false)
$j=Get-Content -Raw -LiteralPath $Raw|ConvertFrom-Json
$cp=$j.completion_probabilities
function Fmt([double]$v){$v.ToString("R",$Inv)}
function LP($e){
  if($null -ne $e.logprob){return [double]$e.logprob}
  if($null -ne $e.prob){$p=[double]$e.prob; if($p -gt 0){return [Math]::Log($p)}}
  return $null
}
function BY($e){
  if($null -ne $e.bytes){$b=@();foreach($x in $e.bytes){$b+=[int]$x};if($b.Count){return $b}}
  $s=[string]$e.token
  if($s.Length -eq 0 -or $s.IndexOf([char]0xFFFD) -ge 0){return $null}
  return @([Text.Encoding]::UTF8.GetBytes($s)|ForEach-Object{[int]$_})
}
function ALTS($e){
  foreach($n in 'top_logprobs','probs'){
    $p=$e.PSObject.Properties[$n]
    if($p -and $p.Value -is [System.Array] -and $p.Value.Count -gt 0){return $p.Value}
  }
  return $null
}
$g=@("# llama.cpp position-0 top-20, prompt_tokens=53")
foreach($a in (ALTS $cp[0])){
  $lp=LP $a; $b=BY $a
  if($null -ne $lp -and $null -ne $b){$g+=("{0}`t{1}" -f (Fmt $lp),($b -join ','))}
}
[IO.File]::WriteAllLines((Join-Path $OutDir 'llamacpp_gold.tsv'),$g,$U8)
$t=@("# llama.cpp teacher-forced continuation, prompt_tokens=53")
foreach($pos in $cp){
  $lp=LP $pos; $b=BY $pos
  if($null -eq $lp -or $null -eq $b){
    $alt=ALTS $pos
    if($alt){ foreach($a in $alt){ if([int]$a.id -eq [int]$pos.id){$lp=LP $a;$b=BY $a;break} } }
  }
  if($null -ne $lp -and $null -ne $b){$t+=("{0}`t{1}" -f (Fmt $lp),($b -join ','))}
}
[IO.File]::WriteAllLines((Join-Path $OutDir 'llamacpp_tf.tsv'),$t,$U8)
Write-Host ("gold lines={0}  tf lines={1}" -f ($g.Count-1),($t.Count-1))
$t | Select-Object -First 4 | ForEach-Object{Write-Host "  $_"}