@echo off
setlocal
set S1=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
set S2=G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
set IDS=248045,8678,198,24342,286,4879,369,716,310,3238,13,13262,678,7047,9522,321,10419,11,6992,5774,310,279,16198,1973,24366,24150,362,13,271,2523,513,48834,13,198,15666,303,799,3299,13,248046,198,248045,846,198,44240,10092,248046,198,248045,74455,198,248068,198
for %%L in (2 4 8 16 24 32 40 47) do (
  bin\fnx_fwd.exe "%S1%" "%S2%" --threads 11 --cached --max-ctx 4096 --chunk 0 --greedy 1 --no-stop --dump-layer %%L --ids %IDS% > logs\S%%L.txt 2>&1
  echo === layer %%L ===
  findstr /C:"res_hc" logs\S%%L.txt
  findstr /C:"greedy ids:" logs\S%%L.txt
)