$root = 'D:\dev\proj\personal\UltraLLM'
foreach ($n in 'strata_matched.json','strata_matched2.json') {
  $p = Join-Path $root $n
  if (-not (Test-Path -LiteralPath $p)) { Write-Host "MISSING $n"; continue }
  $j = Get-Content -Raw -LiteralPath $p | ConvertFrom-Json
  $h = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
  Write-Host ("{0}" -f $n)
  Write-Host ("  id        = {0}" -f $j.id)
  Write-Host ("  created   = {0}" -f $j.created)
  Write-Host ("  prompt_ms = {0}   predicted_ms = {1}   cache_n = {2}" -f `
              $j.timings.prompt_ms, $j.timings.predicted_ms, $j.timings.cache_n)
  Write-Host ("  sha256    = {0}" -f $h.Substring(0,24))
}