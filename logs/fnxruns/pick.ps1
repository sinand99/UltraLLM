param([string]$Files = "", [string]$Dir = "", [int]$Last = 0)

$inv = [System.Globalization.CultureInfo]::InvariantCulture
function N([string]$s) { [double]::Parse($s, $inv) }
function F([double]$d) { $d.ToString('F2', $inv) }

$root = if ($Dir) { $Dir } elseif ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
Write-Host "search root: $root"

$list = @()
if ($Files.Trim()) {
    foreach ($tok in ($Files -split '[,;]')) {
        $t = $tok.Trim().Trim('"').Trim("'")
        if (-not $t) { continue }
        if (Test-Path -LiteralPath $t) { $list += (Resolve-Path -LiteralPath $t).Path; continue }
        $c = Join-Path $root $t
        if (Test-Path -LiteralPath $c) { $list += (Resolve-Path -LiteralPath $c).Path; continue }
        $hit = Get-ChildItem -Path $root -Recurse -Filter (Split-Path $t -Leaf) -File -EA SilentlyContinue |
               Select-Object -First 1
        if ($hit) { $list += $hit.FullName } else { Write-Host "MISSING $t" }
    }
}
if ($list.Count -eq 0) {
    $n = if ($Last -gt 0) { $Last } else { 4 }
    $list = @(Get-ChildItem -Path $root -Recurse -Filter 'fnx_infer_*.log' -File -EA SilentlyContinue |
              Sort-Object LastWriteTime | Select-Object -Last $n | ForEach-Object { $_.FullName })
}
if ($list.Count -eq 0) { Write-Host "NO LOGS FOUND"; exit 1 }

foreach ($f in $list) {
    $wall = @(); $st = @(); $cur = @{}
    foreach ($ln in (Get-Content -LiteralPath $f)) {
        $m = [regex]::Match($ln, 'dense=([0-9.]+) moe_routed=([0-9.]+)')
        if ($m.Success) { $cur.de = N $m.Groups[1].Value; $cur.mo = N $m.Groups[2].Value; continue }
        $m = [regex]::Match($ln, 'A\+B=([0-9.]+) ms')
        if ($m.Success) { $cur.ab = N $m.Groups[1].Value; continue }
        $m = [regex]::Match($ln, 'wall=([0-9.]+) gap=([0-9.]+)')
        if ($m.Success) { $cur.w = N $m.Groups[1].Value; $cur.g = N $m.Groups[2].Value; continue }
        $m = [regex]::Match($ln, 'h2d=([0-9.]+) launch=([0-9.]+) d2h=([0-9.]+) sync=([0-9.]+)')
        if ($m.Success) {
            $cur.h = N $m.Groups[1].Value; $cur.l = N $m.Groups[2].Value
            $cur.d = N $m.Groups[3].Value; $cur.s = N $m.Groups[4].Value
            if ($cur.ContainsKey('w')) { $wall += [pscustomobject]$cur }
            $st += [pscustomobject]$cur; $cur = @{}
        }
    }
    $w = @($wall | Select-Object -Skip 1)
    $s = @($st   | Select-Object -Skip 1)
    Write-Host ("{0}  n={1}" -f (Split-Path $f -Leaf), $w.Count)
    if ($w.Count -eq 0) { Write-Host "  NO DECODE DATA"; continue }
    $calm = @($w | Where-Object { $_.w -lt 85 })
    Write-Host ("  wall mean={0} calm={1} gap={2} >85ms={3}" -f `
        (F (($w | Measure-Object w -Average).Average)), `
        (F (($calm | Measure-Object w -Average).Average)), `
        (F (($w | Measure-Object g -Average).Average)), `
        @($w | Where-Object { $_.w -gt 85 }).Count)
    Write-Host ("  dense={0} moe={1} ab={2}" -f `
        (F (($w | Measure-Object de -Average).Average)), `
        (F (($w | Measure-Object mo -Average).Average)), `
        (F (($w | Measure-Object ab -Average).Average)))
    if ($s.Count -gt 0) {
        $h = ($s | Measure-Object h -Average).Average
        $l = ($s | Measure-Object l -Average).Average
        $d = ($s | Measure-Object d -Average).Average
        $y = ($s | Measure-Object s -Average).Average
        Write-Host ("  h2d={0} launch={1} d2h={2} sync={3} SUM={4}" -f (F $h),(F $l),(F $d),(F $y),(F ($h+$l+$d+$y)))
    }
}