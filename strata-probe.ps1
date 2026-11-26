[CmdletBinding()]
param(
  [string]$ConfigPath = "G:\AI\Text\Apps\Strata\strata-iq3_s.json",
  [int]$Port = 0,
  [string]$ApiKey = $env:STRATA_API_KEY,
  [string]$Model = ""
)
$ErrorActionPreference = 'Stop'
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
if ($Port -eq 0) { $Port = 8080 }
if (-not $Model) { $Model = "qwen3.8-flash-next-iq3_s" }
$base = "http://127.0.0.1:$Port"
$H = @{ 'Accept' = 'application/json' }
if ($ApiKey) { $H['Authorization'] = "Bearer $ApiKey" }

function TryGet($u) {
  try { return Invoke-RestMethod -Uri $u -Headers $H -TimeoutSec 20 }
  catch { return $null }
}
function TryPost($u, $o) {
  try {
    return Invoke-RestMethod -Uri $u -Method Post -Headers $H -ContentType 'application/json' `
             -Body ($o | ConvertTo-Json -Depth 8 -Compress) -TimeoutSec 600
  } catch {
    Write-Host "  POST failed: $($_.Exception.Message)" -ForegroundColor DarkYellow
    if ($_.ErrorDetails.Message) { Write-Host "  $($_.ErrorDetails.Message)" }
    return $null
  }
}

Write-Host "=== endpoint probe ==="
foreach ($p in '/health','/props','/slots','/v1/models') {
  $r = TryGet "$base$p"
  Write-Host ("{0,-14} {1}" -f $p, $(if ($r) { "OK" } else { "-" }))
  if ($p -eq '/props' -and $r) {
    $r | ConvertTo-Json -Depth 6 | Set-Content 'strata_props.json' -Encoding UTF8
    Write-Host "  saved strata_props.json (look for chat_template)"
  }
}

$sys = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
$rawChat = "<|im_start|>system`n$sys<|im_end|>`n<|im_start|>user`nhi<|im_end|>`n<|im_start|>assistant`n<think>`n"

$variants = @(
  @{ n='user only effort=xhigh'; b=@{ messages=@(@{role='user';content='hi'}); reasoning_effort='xhigh' } },
  @{ n='user only effort=high';  b=@{ messages=@(@{role='user';content='hi'}); reasoning_effort='high' } },
  @{ n='sys+user';            b=@{ messages=@(@{role='system';content=$sys},@{role='user';content='hi'}) } },
  @{ n='sys+user effort=low'; b=@{ messages=@(@{role='system';content=$sys},@{role='user';content='hi'}); reasoning_effort='low' } },
  @{ n='user only';           b=@{ messages=@(@{role='user';content='hi'}) } },
  @{ n='no thinking';         b=@{ messages=@(@{role='system';content=$sys},@{role='user';content='hi'}); chat_template_kwargs=@{ enable_thinking=$false } } },
  @{ n='raw as user';         b=@{ messages=@(@{role='user';content=$rawChat}) } },
  @{ n='prefill assistant';   b=@{ messages=@(@{role='system';content=$sys},@{role='user';content='hi'},@{role='assistant';content='';prefix=$true}) } }
)

Write-Host "`n=== prompt_tokens search (target 53) ==="
$best = $null
foreach ($v in $variants) {
  $body = @{ model=$Model; max_tokens=1; temperature=0; logprobs=$true; top_logprobs=20; stream=$false; seed=0 }
  foreach ($k in $v.b.Keys) { $body[$k] = $v.b[$k] }
  $r = TryPost "$base/v1/chat/completions" $body
  if (-not $r) { Write-Host ("{0,-22} FAILED" -f $v.n); continue }
  $pt = $r.usage.prompt_tokens
  $lp0 = $null
  if ($r.choices[0].logprobs.reasoning_content) { $lp0 = $r.choices[0].logprobs.reasoning_content[0] }
  elseif ($r.choices[0].logprobs.content)       { $lp0 = $r.choices[0].logprobs.content[0] }
  $t0 = if ($lp0) { "$($lp0.token) $($lp0.logprob)" } else { "(no logprobs)" }
  Write-Host ("{0,-22} prompt_tokens={1,-4} first={2}" -f $v.n, $pt, $t0)
  if ($pt -eq 53 -and -not $best) { $best = @{ name=$v.n; body=$body } }
}

if (-not $best) {
  Write-Host "`nNo variant produced 53 tokens. Send me this table plus strata_props.json."
  Write-Host "Next step is to read the template and construct the 53-token prompt ourselves."
  exit 2
}

Write-Host "`n=== matched variant: $($best.name) — capturing 16 tokens ==="
$best.body.max_tokens = 16
$r = TryPost "$base/v1/chat/completions" $best.body
$r | ConvertTo-Json -Depth 12 | Set-Content 'strata_matched2.json' -Encoding UTF8

$seq = $null
if ($r.choices[0].logprobs.reasoning_content) { $seq = $r.choices[0].logprobs.reasoning_content }
elseif ($r.choices[0].logprobs.content)       { $seq = $r.choices[0].logprobs.content }

Write-Host "prompt_tokens: $($r.usage.prompt_tokens)"
Write-Host "text: $(if($r.choices[0].message.reasoning_content){$r.choices[0].message.reasoning_content}else{$r.choices[0].message.content})"

# gold.tsv : logprob<TAB>comma-separated raw bytes  (bytes, NOT the string)
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$lines = @("# strata matched capture: $($best.name), prompt_tokens=$($r.usage.prompt_tokens)")
foreach ($e in $seq[0].top_logprobs) {
  $lp = ([double]$e.logprob).ToString("R", $inv)
  $lines += ("{0}`t{1}" -f $lp, ($e.bytes -join ','))
}
[System.IO.File]::WriteAllLines((Join-Path $PWD 'gold.tsv'), $lines,
                                (New-Object System.Text.UTF8Encoding($false)))
Write-Host "gold.tsv first 3:"
$lines[1..3] | ForEach-Object { Write-Host "  $_" }
Write-Host "`nwrote gold.tsv ($($seq[0].top_logprobs.Count) entries) and strata_matched.json"
Write-Host "generated tokens:"
$seq | ForEach-Object { Write-Host ("  {0,-14} {1,10}  bytes={2}" -f $_.token, $_.logprob, ($_.bytes -join ',')) }

$tfLines = @("# teacher-forced continuation: $($best.name), prompt_tokens=$($r.usage.prompt_tokens)")
foreach ($e in $seq) {
  $lp = ([double]$e.logprob).ToString("R", $inv)
  $tfLines += ("{0}`t{1}" -f $lp, ($e.bytes -join ','))
}
[System.IO.File]::WriteAllLines((Join-Path $PWD 'tf_tokens.tsv'), $tfLines,
                                (New-Object System.Text.UTF8Encoding($false)))
Write-Host "wrote tf_tokens.tsv ($($seq.Count) positions)"