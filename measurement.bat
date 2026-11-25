cd /d D:\dev\proj\personal\UltraLLM\logs\fnxruns
set EXE=D:\dev\proj\personal\UltraLLM\bin\fnx_infer.exe
set M1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set M2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set FNX_LAND_PINNED=0
set FNX_HC_FUSED=1
set FNX_ACT_PINNED=1
set FNX_CUDA_GRAPH=1
"%EXE%" "%M1%" "%M2%" --threads 11 > GR.out.txt 2>&1

findstr /C:"step 31:" GR.out.txt
findstr /C:"graph:" GR.out.txt
powershell -NoProfile -ExecutionPolicy Bypass -File pick.ps1 -Dir D:\dev\proj\personal\UltraLLM\logs -Last 1