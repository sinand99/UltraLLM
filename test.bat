cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_fwd.exe "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "G:\AI\Text\Apps\Strata-data\models\IQ3_S\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" --threads 11 --greedy 8 --max-ctx 4096 > logs\window.txt 2>&1
findstr /C:"right after register" /C:"after the 50 GB write" /C:"after tail VirtualLock" /C:"after cudaFreeHost" /C:"after unmapping" /C:"WDDM after pin" logs\window.txt
pause