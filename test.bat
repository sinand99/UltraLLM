for %%G in (8 9 10) do (
  set FNX_ARENA_PIN_GIB=%%G
  for %%R in (1 2 3) do (
    bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 > logs\cov_%%G_%%R.txt 2>&1
  )
)
set FNX_ARENA_PIN_GIB=
findstr /C:"tail locked" /C:"cudaHostRegister=" /C:"step dense" logs\cov_*.txt