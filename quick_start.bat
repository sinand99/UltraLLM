:: after building Release|x64 (see docs/BUILD.md below)
mkdir logs

:: 1) hardware validation + live dashboard (no model needed)
bin\fnx_bench.exe --port 8090 --ram-gb 3 --pcie-mb 256 --gpu --unlock-check
::    open http://127.0.0.1:8090

:: 2) add model-path tests (sequential read + PLE random-row emulation)
bin\fnx_bench.exe --port 8090 --model D:\models\fnx --disk-gb 8 --ple-seconds 6

:: 3) validate the GGUF + allocation, print exact memory plan
bin\fnx_pack.exe --inspect D:\models\fnx\IQ3_S-00001.gguf --alloc D:\models\fnx\IQ3_S.rco-allocation.txt
bin\fnx_pack.exe --inspect D:\models\fnx\IQ3_S-00002.gguf
bin\fnx_pack.exe --inspect D:\models\fnx\mmproj-Q8_0.gguf

:: 4) integrity + disk throughput
bin\fnx_pack.exe --sha256 D:\models\fnx\IQ3_S-00001.gguf

:: 5) unlock A/B: run --gpu --unlock-check before and after the UEFI tool, compare TFLOPS