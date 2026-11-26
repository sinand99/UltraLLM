# ============================================================================
# fnx_llamacpp_capture.ps1 — P1a decisive measurement + P1c greedy oracle
#
# Prompt is the SAME 53 tokens as apps/fnx_fwd/main.cpp IDS[] and the same
# text as the Strata probe's $rawChat. Verified two ways (id array + /tokenize).
#
# Outputs in -OutDir:
#   llamacpp_gold.tsv     pos-0 top-20   logprob<TAB>b0,b1,...
#   llamacpp_tf.tsv       16 positions   same format (chosen token)
#   llamacpp_greedy.txt   ids, space separated
#   llamacpp_matched.json self-describing capture
#   llamacpp_raw.json     untouched server response
#   llamacpp_server.log   server stdout (+ .err)
#
# THE DECISIVE NUMBER is printed by this script: RMS(llama.cpp vs Strata),
# computed from llamacpp_gold.tsv and Strata's gold.tsv. No model needed.
#
# PRE-REGISTERED RULE (STATUS_26-11-2026.md §2.9):
#   ~0.8  => RMS<0.05 unachievable for any independent engine; re-specify P1a
#            on §19b (top-1 + KL) + greedy parity, as a §0 correction row.
#   ~0.05 => our 0.819729 is real; implement chunked GDN prefill first.
# ============================================================================
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Server,   # llama-server.exe
    [Parameter(Mandatory=$true)][string]$Shard1,   # ...-00001-of-00002.gguf
    [string]$OutDir     = ".",
    [string]$StrataGold = "",       # Strata gold.tsv; default <OutDir>\gold.tsv
    [int]   $Port       = 8099,
    [int]   $Threads    = 11,
    [int]   $Ctx        = 4096,
    [int]   $Greedy     = 16,       # matches the Strata capture's max_tokens
    [int]   $NProbs     = 20,
    [int]   $TimeoutSec = 2400,
    [string]$ExtraArgs  = "--load-mode none",   # your setting; NO -ngl anywhere
    [switch]$SkipServer,
    [switch]$LeaveServer,
    [double]$Temp = 0,
    [int]$TopK = 0
)

$ErrorActionPreference = 'Stop'
$Inv = [System.Globalization.CultureInfo]::InvariantCulture
$U8  = New-Object System.Text.UTF8Encoding($false)

# ---- frozen prompt: identical to IDS[] and to the Strata probe's $rawChat ----
$PromptIds = @(
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13,
    5044, 1683, 15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814,
    47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
    279, 1534, 4087, 13, 248046, 198, 248045, 846, 198, 5834, 248046, 198,
    248045, 74455, 198, 248068, 198
)
if ($PromptIds.Count -ne 53) { throw "prompt must be 53 ids, got $($PromptIds.Count)" }

$sys = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
$rawChat = "<|im_start|>system`n$sys<|im_end|>`n<|im_start|>user`nhi<|im_end|>`n<|im_start|>assistant`n<think>`n"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir  = (Resolve-Path $OutDir).Path
$logPath = Join-Path $OutDir 'llamacpp_server.log'
$base    = "http://127.0.0.1:$Port"
if (-not $StrataGold) { $StrataGold = Join-Path $OutDir 'gold.tsv' }

function Write-Text([string]$p,[string]$s){ [IO.File]::WriteAllText($p,$s,$U8) }
function Fmt([double]$v){ $v.ToString("R",$Inv) }

function Get-Bytes($e) {
    if ($null -ne $e.bytes) {
        $b=@(); foreach($x in $e.bytes){ $b += [int]$x }
        if ($b.Count -gt 0) { return $b }
    }
    $s = [string]$e.token
    if ($s.Length -eq 0) { return $null }
    if ($s.IndexOf([char]0xFFFD) -ge 0) { return $null }   # lossy -> refuse
    return @([Text.Encoding]::UTF8.GetBytes($s) | ForEach-Object { [int]$_ })
}

function Post-Json([string]$url,$obj) {
    $j = $obj | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -Uri $url -Method Post -TimeoutSec $TimeoutSec `
            -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($j))
    return $r.Content
}

# ---- gold.tsv reader: key = canonical raw-byte string ----
function Read-Gold([string]$path) {
    $h = @{}
    foreach ($ln in [IO.File]::ReadAllLines($path)) {
        $t = $ln.TrimStart()
        if ($t.Length -eq 0 -or $t[0] -eq '#') { continue }
        $i = $t.IndexOf("`t"); if ($i -lt 0) { continue }
        $lps = $t.Substring(0,$i).Replace(',','.')
        $bs  = ($t.Substring($i+1) -split '[,\s]+' | Where-Object { $_ -ne '' })
        if ($bs.Count -eq 0) { continue }
        $key = ($bs -join ',')
        $h[$key] = [double]::Parse($lps,$Inv)
    }
    return $h
}

$proc = $null
try {
    if (-not $SkipServer) {
        if (-not (Test-Path $Server)) { throw "llama-server not found: $Server" }
        if (-not (Test-Path $Shard1)) { throw "shard not found: $Shard1" }
        # NO -ngl: automatic fitting. NO --no-mmap / --mlock.
        $argList = @('-m', "`"$Shard1`"", '--host','127.0.0.1','--port',"$Port",
                     '-t',"$Threads",'-c',"$Ctx",'--parallel','1','--no-warmup')
        if ($ExtraArgs.Trim()) { $argList += ($ExtraArgs.Trim() -split '\s+') }
        Write-Host "[fnx] llama-server $Port  t=$Threads c=$Ctx  extra='$ExtraArgs'" -ForegroundColor Cyan
        $proc = Start-Process -FilePath $Server -ArgumentList $argList -PassThru `
                    -RedirectStandardOutput $logPath -RedirectStandardError "$logPath.err" `
                    -WindowStyle Hidden
        $sw=[Diagnostics.Stopwatch]::StartNew(); $ok=$false
        while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
            if ($proc.HasExited) { break }
            try { $h=Invoke-WebRequest "$base/health" -TimeoutSec 5 -UseBasicParsing
                  if ($h.StatusCode -eq 200) { $ok=$true; break } } catch {}
            Start-Sleep -Milliseconds 1500
        }
        if (-not $ok) {
            foreach ($f in @($logPath,"$logPath.err")) {
                if (Test-Path $f) { Write-Host "`n--- tail $f ---" -ForegroundColor Yellow
                                    Get-Content $f -Tail 40 | ForEach-Object { Write-Host $_ } }
            }
            throw "server never became ready (exit=$($proc.HasExited)). See log tail above."
        }
        Write-Host "[fnx] ready in $([int]$sw.Elapsed.TotalSeconds)s" -ForegroundColor Green
    }

    # ---- cross-check: does the TEXT tokenize to the frozen ids? ----
    try {
        $tk = (Post-Json "$base/tokenize" @{ content=$rawChat; add_special=$false }) | ConvertFrom-Json
        $got = @($tk.tokens | ForEach-Object { [int]$_ })
        $same = ($got.Count -eq 53)
        if ($same) { for($i=0;$i -lt 53;$i++){ if($got[$i] -ne $PromptIds[$i]){ $same=$false; break } } }
        Write-Host ("[fnx] /tokenize rawChat -> {0} ids, matches frozen 53: {1}" -f `
                    $got.Count, $(if($same){'YES'}else{'NO'})) -ForegroundColor $(if($same){'Green'}else{'Yellow'})
        if (-not $same) { Write-Host "  (id-array path is authoritative; text check is advisory)" }
    } catch { Write-Host "[fnx] /tokenize unavailable: $($_.Exception.Message)" -ForegroundColor DarkYellow }

    # ---- capture: pos-0 top-20 AND 16 chosen tokens in ONE request ----
    Write-Host "[fnx] POST /completion  prompt=53 ids  n_predict=$Greedy  n_probs=$NProbs"
    $raw = Post-Json "$base/completion" @{
        prompt=$PromptIds; n_predict=$Greedy; temperature=$Temp; top_k=$TopK; top_p=1.0
        min_p=0.0; repeat_penalty=1.0; seed=0; n_probs=$NProbs
        post_sampling_probs=$false; stream=$false; cache_prompt=$false; ignore_eos=$true
    }
    Write-Text (Join-Path $OutDir 'llamacpp_raw.json') $raw
    $resp = $raw | ConvertFrom-Json

    $ev = [int]$resp.tokens_evaluated
    if ($ev -ne 53) { throw "tokens_evaluated=$ev, expected 53. Prompt altered (BOS/template). Aborting." }
    $cp = $resp.completion_probabilities
    if ($null -eq $cp -or $cp.Count -lt 1) { throw "no completion_probabilities" }
    Write-Host "[fnx] tokens_evaluated=53 OK   positions=$($cp.Count)" -ForegroundColor Green

    # ---- gold.tsv (position 0 top-20) ----
    # The alternatives array is 'probs' in some llama.cpp builds and
    # 'top_logprobs' in others. Find it by shape; never guess the name.
    $p0 = $cp[0]; $alts = $null; $altKey = ''
    foreach ($n in @('probs','top_logprobs','probs_top','alternatives')) {
        $pr = $p0.PSObject.Properties[$n]
        if ($pr -and $pr.Value -is [System.Array] -and $pr.Value.Count -gt 0) {
            $alts = $pr.Value; $altKey = $n; break
        }
    }
    if (-not $alts) {
        foreach ($pr in $p0.PSObject.Properties) {
            if ($pr.Value -is [System.Array] -and $pr.Value.Count -gt 1) {
                $alts = $pr.Value; $altKey = $pr.Name; break
            }
        }
    }
    if (-not $alts) {
        Write-Host ("[fnx] position-0 keys: " + (($p0.PSObject.Properties.Name) -join ', ')) -ForegroundColor Yellow
        throw "no alternatives array found on completion_probabilities[0]"
    }
    Write-Host "[fnx] alternatives key='$altKey' count=$($alts.Count)"
    Write-Host ("[fnx] alt[0] keys: " + (($alts[0].PSObject.Properties.Name) -join ', '))

    $rows=@()
    foreach ($a in $alts) {
        $lp = $null
        if ($null -ne $a.logprob) { $lp = [double]$a.logprob }
        else { $p = [double]$a.prob; if ($p -le 0) { continue }; $lp = [Math]::Log($p) }
        $rows += [pscustomobject]@{ id=[int]$a.id; token=[string]$a.token
                                    bytes=(Get-Bytes $a); prob=[Math]::Exp($lp); logprob=$lp }
    }
    $rows = @($rows | Sort-Object logprob -Descending | Select-Object -First $NProbs)
    if (@($rows | Where-Object { $_.logprob -lt -1e-9 }).Count -lt 2) {
        Write-Host "[fnx] WARNING: distribution is one-hot. Re-run with -Temp 1 -TopK 1" -ForegroundColor Yellow
        Write-Host "[fnx] (top_k=1 keeps sampling greedy; temp=1 keeps the true softmax)" -ForegroundColor Yellow
    }
    $gl = @("# llama.cpp capture, position 0, frozen 53-token prompt",
            "# temperature=0 n_probs=$NProbs threads=$Threads ctx=$Ctx extra='$ExtraArgs'",
            "# logprob = ln(prob). bytes = raw BPE bytes.")
    foreach ($r in $rows) { if ($null -ne $r.bytes) { $gl += ("{0}`t{1}" -f (Fmt $r.logprob), ($r.bytes -join ',')) } }
    Write-Text (Join-Path $OutDir 'llamacpp_gold.tsv') (($gl -join "`n") + "`n")

    # ---- tf.tsv: chosen token per position, read from the SAME array the
    # gold path already located. Some builds carry no scalar prob/logprob
    # on the position object at all -- only id/token/bytes + the array.
    $t=@("# llama.cpp teacher-forced continuation, prompt_tokens=53")
    foreach($pos in $cp){
        $pa=$pos.PSObject.Properties[$altKey]
        if(-not $pa){ continue }
        $arr=@($pa.Value)
        if($arr.Count -lt 1){ continue }
        # at temp 0 the chosen token is the argmax; match by id to be safe
        $ch=$null
        foreach($a in $arr){ if([int]$a.id -eq [int]$pos.id){ $ch=$a; break } }
        if($null -eq $ch){ $ch=$arr[0] }
        $lp=$null
        if($null -ne $ch.logprob){ $lp=[double]$ch.logprob }
        elseif($null -ne $ch.prob){ $d=[double]$ch.prob; if($d -gt 0){ $lp=[Math]::Log($d) } }
        if($null -eq $lp){ continue }
        $b=Get-Bytes $ch
        if($null -eq $b){ continue }
        $t+=("{0}`t{1}" -f (Fmt $lp),($b -join ','))
    }
    Write-Text (Join-Path $OutDir 'llamacpp_tf.tsv') (($t -join "`n") + "`n")
    Write-Host ("tf lines: {0}" -f ($t.Count-1))
    Write-Text (Join-Path $OutDir 'llamacpp_greedy.txt') ($ids -join ' ')

    Write-Text (Join-Path $OutDir 'llamacpp_matched.json') (([pscustomobject]@{
        source='llama.cpp'; server=$Server; shard1=$Shard1; extra_args=$ExtraArgs
        threads=$Threads; ctx=$Ctx; temperature=0; n_probs=$NProbs
        prompt_ids=$PromptIds; prompt_text=$rawChat; tokens_evaluated=$ev
        greedy_ids=$ids; position0=$rows
        captured_utc=(Get-Date).ToUniversalTime().ToString('o')
    } | ConvertTo-Json -Depth 8))

    Write-Host "`n=== capture OK ===" -ForegroundColor Green
    Write-Host ("gold rows : {0}" -f @($rows | Where-Object { $null -ne $_.bytes }).Count)
    Write-Host ("greedy ids: {0}" -f ($ids -join ' '))
    $ours8 = @(1596,1144,310,5707,310,1156,25,328)
    Write-Host ("ours  8   : {0}" -f ($ours8 -join ' '))
    if ($ids.Count -ge 8) {
        $m=$true; for($i=0;$i -lt 8;$i++){ if($ids[$i] -ne $ours8[$i]){ $m=$false } }
        Write-Host ("greedy 8/8 vs ours: {0}" -f $(if($m){'MATCH'}else{'DIFFERS'}))
    }

    # ================= THE DECISIVE NUMBER: llama.cpp vs Strata =================
    Write-Host "`n=== llama.cpp vs Strata (no model needed) ===" -ForegroundColor Cyan
    if (-not (Test-Path $StrataGold)) {
        Write-Host "Strata gold not found: $StrataGold" -ForegroundColor Yellow
        Write-Host "Re-run with -StrataGold <path to Strata gold.tsv> to get the verdict."
    } else {
        $A = Read-Gold $StrataGold          # Strata
        $B = Read-Gold (Join-Path $OutDir 'llamacpp_gold.tsv')
        $common = @($A.Keys | Where-Object { $B.ContainsKey($_) })
        if ($common.Count -lt 2) { throw "only $($common.Count) common tokens; cannot compare" }
        $se=0.0; $kl=0.0; $mass=0.0
        foreach ($k in $common) {
            $d = $B[$k] - $A[$k]; $se += $d*$d
            $pg = [Math]::Exp($A[$k]); $mass += $pg; $kl += $pg * (-$d)
        }
        $rms = [Math]::Sqrt($se / $common.Count)
        $aTop = ($A.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 1).Key
        $bTop = ($B.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 1).Key
        Write-Host ("  Strata entries={0}  llama.cpp entries={1}  common={2}" -f $A.Count,$B.Count,$common.Count)
        Write-Host ("  top1 Strata bytes={0}  llama.cpp bytes={1}  -> {2}" -f `
                    $aTop,$bTop,$(if($aTop -eq $bTop){'MATCH'}else{'MISMATCH'}))
        Write-Host ("  RMS({0})        = {1:F6}" -f $common.Count,$rms) -ForegroundColor Green
        Write-Host ("  KL(Strata||llamacpp) = {0:F6} nats over {1:P4} mass" -f $kl,$mass)
        Write-Host ("  ours vs Strata (known) = 0.819729")
        Write-Host "`n  PRE-REGISTERED VERDICT:" -ForegroundColor Cyan
        if ($rms -ge 0.40) {
            Write-Host ("  {0:F6} >= 0.40  => RMS<0.05 is UNACHIEVABLE cross-engine." -f $rms) -ForegroundColor Yellow
            Write-Host  "  Re-specify P1a on §19b (top-1 + KL<0.060) + greedy parity; log as §0 correction."
        } elseif ($rms -le 0.15) {
            Write-Host ("  {0:F6} <= 0.15  => our 0.819729 is REAL." -f $rms) -ForegroundColor Yellow
            Write-Host  "  Implement chunked GDN prefill (build_delta_net_chunking) first."
        } else {
            Write-Host ("  {0:F6} is between the bands -> ambiguous, do not decide. Send the number." -f $rms) -ForegroundColor Yellow
        }
    }

    Write-Host "`n--- next: ours vs llama.cpp (engine runs) ---" -ForegroundColor Cyan
    Write-Host @"
set FNX_HC_FUSED=0
set FNX_MOE_GPU=0
set FNX_PCIE_TIER=0
set FNX_ACT_PINNED=0
set FNX_LAND_PINNED=0
set FNX_CUDA_GRAPH=0
set FNX_DOT_FP32=0
set FNX_FAST_SIG=0
set FNX_ROPE_GPTJ=1

fnx_fwd.exe <s1> <s2> --gold-file "$OutDir\llamacpp_gold.tsv"
fnx_fwd.exe <s1> <s2> --tf-file   "$OutDir\llamacpp_tf.tsv"
fnx_fwd.exe <s1> <s2> --greedy 8 --gold-ids $($ours8 -join ',')
"@
}
finally {
    if ($proc -and -not $LeaveServer -and -not $proc.HasExited) {
        Write-Host "[fnx] stopping server"
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}