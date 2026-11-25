param([Parameter(Mandatory=$true)][string]$Json, [string]$OutDir = ".")
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$j = Get-Content -Raw -LiteralPath $Json | ConvertFrom-Json
Write-Host ("prompt_tokens={0} completion_tokens={1}" -f $j.usage.prompt_tokens, $j.usage.completion_tokens)

$arr = $null; $where = ""
foreach ($p in $j.choices[0].logprobs.PSObject.Properties) {
    $v = $p.Value
    if ($v -is [System.Array] -and $v.Count -gt 0) {
        if ($v[0].PSObject.Properties.Name -contains 'top_logprobs') { $arr = $v; $where = $p.Name; break }
    }
}
if (-not $arr) { Write-Host "NO per-position array found under logprobs"; exit 1 }
Write-Host ("array: logprobs.{0}, {1} positions" -f $where, $arr.Count)

function Fmt($e) {
    if ($null -eq $e.bytes) { return $null }
    $s = ([double]$e.logprob).ToString("F6", $inv)
    $b = ($e.bytes | ForEach-Object { ([int]$_).ToString($inv) }) -join ","
    return ($s + "`t" + $b)
}

$tf = @("# tf from $Json prompt_tokens=" + $j.usage.prompt_tokens)
foreach ($e in $arr) { $l = Fmt $e; if ($l) { $tf += $l } }
$tf | Set-Content -LiteralPath (Join-Path $OutDir "matched_tf.tsv") -Encoding ASCII

$g = @("# position-0 top-20 from $Json prompt_tokens=" + $j.usage.prompt_tokens)
foreach ($e in $arr[0].top_logprobs) { $l = Fmt $e; if ($l) { $g += $l } }
$g | Set-Content -LiteralPath (Join-Path $OutDir "matched_gold.tsv") -Encoding ASCII

Write-Host ("wrote matched_tf.tsv ({0} lines), matched_gold.tsv ({1} lines)" -f ($tf.Count-1), ($g.Count-1))
Write-Host "--- matched_gold.tsv first 5 ---"
$g | Select-Object -First 6 | ForEach-Object { Write-Host $_ }