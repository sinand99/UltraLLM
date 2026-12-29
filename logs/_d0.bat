set FNX_MQ_DIRECT=0
bin\fnx_fwd.exe --config configs\qwen4exp-iq3-s.json --test-file data\test53.txt --max-new-tokens 20 > logs\_d0.out 2>&1
