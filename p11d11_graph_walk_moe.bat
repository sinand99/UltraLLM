apps\build\Release\fnx_fwd_p2.exe --model "G:\AI\Text\Apps\Strata-data\qwen3-next-80b-a3b-iq3s-fixed.gguf" --layers 0-96 --max-seq 1024 --pp 64 --pm 2048 --threads 16 --dense-gpu --ple-dag --ple-graph --ple-async --ple-async-min 2 --moe-gpu --moe-max-t 4 --moe-stages 2560mb --moe-hbm 4200mb --moe-prefetch --moe-pf-threshold 0.1 --moe-pin --moe-pin-min 200 --moe-pin-max 8000 --gdn-cache-dev --qsa-dev --fa-dev --dense-h2d --pp-cap 0 --pp-bud 99999 --dense-async --dense-streams 16 --dense-graph
set P10E_OFF=1
set P11D_AOT=0
set P11D_MOE=1
set P11D_GRAPH=1
set P11D_WALK=1
apps\build\Release\fnx_fwd_p2.exe --model "G:\AI\Text\Apps\Strata-data\qwen3-next-80b-a3b-iq3s-fixed.gguf" --layers 0-96 --max-seq 1024 --pp 64 --pm 2048 --threads 16 --out-token --pp-stream --dense-gpu --ple-dag --ple-graph --ple-async --ple-async-min 2 --moe-gpu --moe-max-t 4 --moe-stages 2560mb --moe-hbm 4200mb --moe-prefetch --moe-pf-threshold 0.1 --moe-pin --moe-pin-min 200 --moe-pin-max 8000 --gdn-cache-dev --qsa-dev --fa-dev --pp-cap 0 --pp-bud 99999 --dense-graph