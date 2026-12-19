@echo off
rem P10 parity bisect - localizes the KL regression on the 53-token probe.
rem Facts from logs (same 53-token probe, same golden):
rem   12-18 00:14 ssmout_gemm_gate.txt : PARITY PASS KL=0.0512 (no MC selftests -> pre-MC build)
rem   12-18 03:24 lg_cmp.txt           : FAIL top1 OK but KL=0.3025, 7/20 (FIRST build with q8/q5 MC selftests)
rem   12-19 17:51 forward.bat run      : FAIL top1 WRONG KL=10.19 (current tree)
rem Gate for every run below: PARITY: PASS + KL < 0.060 + top1 = id 1596.
rem Print one verdict block per config; FIRST PASS names the broken subsystem.
cd /d D:\dev\proj\personal\UltraLLM
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo [pb] run A: FNX_GEMV_MULTI=0 (no multi-column GEMV at all: P10d/P10e kernels off) ...
set FNX_GEMV_MULTI=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\pb_a.txt 2>&1
set FNX_GEMV_MULTI=

echo [pb] run B: FNX_GEMV_PIPE=0 (P10e two-stage pipeline off, MC kernels stay) ...
set FNX_GEMV_PIPE=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\pb_b.txt 2>&1
set FNX_GEMV_PIPE=

echo [pb] run C: FNX_GEMV_R=1 (no tuner, no table: R=1 everywhere) ...
set FNX_GEMV_R=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\pb_c.txt 2>&1
set FNX_GEMV_R=

echo [pb] run D: FNX_MC_Q8=0 FNX_MC_Q5=0 (Q8/Q5 MC paths off, q6k MC stays) ...
set FNX_MC_Q8=0
set FNX_MC_Q5=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --max-ctx 4096 > logs\pb_d.txt 2>&1
set FNX_MC_Q8=
set FNX_MC_Q5=

echo.
echo ---- verdicts ----
for %%f in (a b c d) do (
  echo === pb_%%f ===
  findstr /C:"top1            =" /C:"top20 overlap" /C:"KL(gold" /C:"PARITY" logs\pb_%%f.txt
)
echo.
echo Full blocks: logs\pb_a.txt pb_b.txt pb_c.txt pb_d.txt (grep "=== verdict ===")
pause
