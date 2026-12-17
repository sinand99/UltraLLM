@echo off
setlocal enabledelayedexpansion

set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf

echo === CUDA Graph Capture/Replay Test ===
echo.

echo [1/3] Running baseline (no graph)...
set FNX_DIAG=1
set FNX_GRAPH_CAPTURE=0
set FNX_GRAPH_REPLAY=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\graph_baseline.txt 2>&1
echo Baseline complete.

echo.
echo [2/3] Running with graph capture...
set FNX_DIAG=1
set FNX_GRAPH_CAPTURE=1
set FNX_GRAPH_REPLAY=0
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\graph_capture.txt 2>&1
echo Capture complete.

echo.
echo [3/3] Running with graph replay...
set FNX_DIAG=1
set FNX_GRAPH_CAPTURE=0
set FNX_GRAPH_REPLAY=1
bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --ids-file probe_long\long_prompt_ids.txt --greedy 32 --max-ctx 4096 --chunk 512 > logs\graph_replay.txt 2>&1
echo Replay complete.

echo.
echo === Comparing Results ===
echo.

echo Baseline greedy IDs:
findstr "greedy ids" logs\graph_baseline.txt

echo.
echo Capture greedy IDs:
findstr "greedy ids" logs\graph_capture.txt

echo.
echo Replay greedy IDs:
findstr "greedy ids" logs\graph_replay.txt

echo.
echo === Performance Comparison ===
echo.

echo Baseline timing:
findstr "fwd: step dense" logs\graph_baseline.txt | findstr /C:"wall="

echo.
echo Capture timing:
findstr "fwd: step dense" logs\graph_capture.txt | findstr /C:"wall="

echo.
echo Replay timing:
findstr "fwd: step dense" logs\graph_replay.txt | findstr /C:"wall="

echo.
echo === Graph Logs ===
echo.

echo Capture log entries:
findstr "graph:" logs\graph_capture.txt

echo.
echo Replay log entries:
findstr "graph:" logs\graph_replay.txt

echo.
echo Test complete. Check logs\graph_*.txt for full details.

endlocal