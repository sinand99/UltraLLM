[CmdletBinding()]
param(
  [string]$ConfigPath = "G:\AI\Text\Apps\Strata\strata-iq3_s.json",
  [int]$Port = 0,
  [string]$ApiKey = $env:STRATA_API_KEY,
  [string]$Model = "",
  [ValidateSet('ids','raw','chat')][string]$Mode = 'ids',
  [int]$Steps = 16,
  [string]$OutFile = "strata_golden.json"
)

$ErrorActionPreference = 'Stop'

# ---- config (keys in the dumped file carry trailing spaces; trim them) ----
if (Test-Path $ConfigPath) {
  $raw = Get-Content $ConfigPath -Raw | ConvertFrom-Json
  $cfg = @{}
  foreach ($p in $raw.PSObject.Properties) { $cfg[$p.Name.Trim()] = $p.Value }
  if ($Port -eq 0 -and $cfg.ContainsKey('port'))       { $Port  = [int]$cfg['port'] }
  if (-not $Model -and $cfg.ContainsKey('model_name')) { $Model = [string]$cfg['model_name'] }
  if (-not $ApiKey -and $cfg.ContainsKey('api_key')) {
    $k = $cfg['api_key']
    if ($k -is [array]) { $ApiKey = [string]$k[0] } else { $ApiKey = [string]$k }
  }
}
if ($Port -eq 0)  { $Port  = 8080 }
if (-not $Model)  { $Model = "qwen3.8-flash-next-iq3_s" }
$base = "http://127.0.0.1:$Port"

$H = @{ 'Accept' = 'application/json' }
if ($ApiKey) { $H['Authorization'] = "Bearer $ApiKey" }
Write-Host "base=$base  model=$Model  key=$(if($ApiKey){'set ('+$ApiKey.Length+' chars)'}else{'MISSING'})"

function Post-Json($url, $obj) {
  $json = $obj | ConvertTo-Json -Depth 8 -Compress
  try {
    return Invoke-RestMethod -Uri $url -Method Post -Headers $H `
             -ContentType 'application/json' -Body $json -TimeoutSec 900
  } catch {
    Write-Host "POST $url failed: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ErrorDetails.Message) { Write-Host $_.ErrorDetails.Message }
    return $null
  }
}

# ---- reachability + auth ----
try { Invoke-RestMethod -Uri "$base/health" -Headers $H -TimeoutSec 15 | Out-Null
      Write-Host "health: OK" } catch { Write-Host "health: $($_.Exception.Message)" }
try { $mm = Invoke-RestMethod -Uri "$base/v1/models" -Headers $H -TimeoutSec 15
      Write-Host "models:"; $mm.data | ForEach-Object { Write-Host "  $($_.id)" } }
catch { Write-Host "models: $($_.Exception.Message)"; if ($_.ErrorDetails.Message) { $_.ErrorDetails.Message } }

$ids = @(248045,8678,198,24342,286,4879,369,716,310,830,11553,13,
         5044,1683,15060,1472,279,3274,11,9307,1328,30800,11,2814,
         47675,25605,11,321,60445,55404,11,27224,11,321,30246,303,
         279,1534,4087,13,248046,198,248045,846,198,5834,248046,198,
         248045,74455,198,248068,198)
Write-Host "prompt ids: $($ids.Count) (must be 53)"

$sys = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
$rawPrompt = "<|im_start|>system`n$sys<|im_end|>`n<|im_start|>user`nhi<|im_end|>`n<|im_start|>assistant`n<think>`n"

$r = $null
switch ($Mode) {
  'ids' {
    $r = Post-Json "$base/v1/completions" @{
      model=$Model; prompt=$ids; max_tokens=$Steps; temperature=0
      logprobs=20; stream=$false; seed=0
    }
  }
  'raw' {
    $r = Post-Json "$base/v1/completions" @{
      model=$Model; prompt=$rawPrompt; max_tokens=$Steps; temperature=0
      logprobs=20; stream=$false; seed=0
    }
  }
  'chat' {
    $r = Post-Json "$base/v1/chat/completions" @{
      model=$Model
      messages=@(@{role='system';content=$sys}, @{role='user';content='hi'})
      max_tokens=$Steps; temperature=0; logprobs=$true; top_logprobs=20
      stream=$false; seed=0
    }
  }
}
if (-not $r) { Write-Host "no result; try -Mode raw or -Mode chat" -ForegroundColor Yellow; exit 1 }

$r | ConvertTo-Json -Depth 12 | Set-Content $OutFile -Encoding UTF8
Write-Host "`nsaved: $OutFile"

Write-Host "`n--- usage (prompt_tokens must be 53) ---"
$r.usage | ConvertTo-Json -Depth 4

$c = $r.choices[0]
Write-Host "`n--- continuation text ---"
if ($c.text)                 { $c.text }
elseif ($c.message.content)  { $c.message.content }
if ($c.message.reasoning_content) { "[reasoning] " + $c.message.reasoning_content }
Write-Host "finish_reason: $($c.finish_reason)"

Write-Host "`n--- position 0 logprobs ---"
if ($c.logprobs.top_logprobs) { $c.logprobs.top_logprobs[0] | ConvertTo-Json -Depth 6 }
elseif ($c.logprobs.content)  { $c.logprobs.content[0]      | ConvertTo-Json -Depth 6 }
else { $c.logprobs | ConvertTo-Json -Depth 6 }