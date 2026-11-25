$inv  = [System.Globalization.CultureInfo]::InvariantCulture
$root = 'D:\dev\proj\personal\UltraLLM'
$logs = Get-ChildItem -Path $root -Recurse -Filter 'fnx_infer_2026*.log' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 4
Write-Host ("FOUND {0} LOGS" -f $logs.Count)
if ($logs.Count -lt 4) { Write-Host "STOP - expected 4"; exit 1 }

$tags = @('S0','S30','HL','S0b')
function N([string]$s) { [double]::Parse($s, $inv) }
function F([double]$d) { $d.ToString('F2', $inv) }

$all = @()
for ($i = 0; $i -lt 4; $i++) {
    $f = $logs[$i]; $tag = $tags[$i]
    $lines = Get-Content -LiteralPath $f.FullName
    Write-Host ("=== {0}  {1}" -f $tag, $f.Name)
    foreach ($pat in @('hot arena:','ExpertArena: pinned:')) {
        $hit = $lines | Select-String -SimpleMatch $pat | Select-Object -First 2
        foreach ($h in $hit) {
            $k = $h.Line.IndexOf($pat)
            Write-Host ("    " + $h.Line.Substring($k))
        }
    }
    $cur = @{}; $rows = @()
    foreach ($ln in $lines) {
        $m = [regex]::Match($ln,'dense=([0-9.]+) moe_routed=([0-9.]+) gdn_recur=([0-9.]+) head=([0-9.]+) \(sum=([0-9.]+)\)')
        if ($m.Success) { $cur.dense=N $m.Groups[1].Value; $cur.moe=N $m.Groups[2].Value; $cur.sum=N $m.Groups[5].Value; continue }
        $m = [regex]::Match($ln,'A\+B=([0-9.]+) ms -> ([0-9.]+) GB/s')
        if ($m.Success) { $cur.ab=N $m.Groups[1].Value; $cur.gbs=N $m.Groups[2].Value; continue }
        $m = [regex]::Match($ln,'d2h=([0-9.]+)')
        if ($m.Success) { $cur.d2h=N $m.Groups[1].Value; continue }
        $m = [regex]::Match($ln,'streamed=(\d+)')
        if ($m.Success) { $cur.str=[int]$m.Groups[1].Value; continue }
        $m = [regex]::Match($ln,'wall=([0-9.]+) gap=([0-9.]+)')
        if ($m.Success) { $cur.wall=N $m.Groups[1].Value; $cur.gap=N $m.Groups[2].Value; continue }
        $m = [regex]::Match($ln,'fwd: mem: faults=\d+ \(\+(\d+)\) ws=\d+ MB \(([+-]?\d+)\)')
        if ($m.Success) {
            $cur.f=[int]$m.Groups[1].Value; $cur.dw=[int]$m.Groups[2].Value
            $rows += [pscustomobject]$cur; $cur = @{}
        }
    }
    $dec = @($rows | Select-Object -Skip 1)
    Write-Host ("    decode steps={0}  prefill faults={1}" -f $dec.Count, $rows[0].f)
    if ($dec.Count -gt 0) {
        $mw = ($dec | Measure-Object wall -Average).Average
        $mf = ($dec | Measure-Object f    -Average).Average
        $xf = ($dec | Measure-Object f    -Maximum).Maximum
        $md = ($dec | Measure-Object d2h  -Average).Average
        $mg = ($dec | Measure-Object gbs  -Average).Average
        $ms = ($dec | Measure-Object str  -Average).Average
        $n90 = @($dec | Where-Object { $_.wall -gt 90 }).Count
        Write-Host ("    MEAN wall={0} ({1} t/s) d2h={2} gbs={3} streamed={4} faults={5} maxfaults={6} steps>90ms={7}" -f `
            (F $mw), (F (1000/$mw)), (F $md), (F $mg), (F $ms), (F $mf), $xf, $n90)
    }
    $s = 0
    foreach ($r in $dec) {
        $all += ("{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11}" -f `
            $tag,$s,(F $r.wall),(F $r.gap),(F $r.sum),(F $r.dense),(F $r.moe),(F $r.ab),(F $r.d2h),$r.str,$r.f,$r.dw)
        $s++
    }
}
Write-Host ""
Write-Host "tag,step,wall,gap,sum,dense,moe,ab,d2h,streamed,faults,dws"
$all | ForEach-Object { Write-Host $_ }