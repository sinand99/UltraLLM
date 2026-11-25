$base = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml"
$dest = "src\vendor\ggml"

# Force download the core headers and source
Invoke-WebRequest -Uri "$base/include/ggml.h" -OutFile "$dest\ggml.h"
Invoke-WebRequest -Uri "$base/src/ggml-impl.h" -OutFile "$dest\ggml-impl.h"
Invoke-WebRequest -Uri "$base/src/ggml-common.h" -OutFile "$dest\ggml-common.h"
Invoke-WebRequest -Uri "$base/src/ggml-quants.c" -OutFile "$dest\ggml-quants.c"

# ggml-quants.h location varies by commit, try both
try { Invoke-WebRequest -Uri "$base/include/ggml-quants.h" -OutFile "$dest\ggml-quants.h" -ErrorAction Stop }
catch { Invoke-WebRequest -Uri "$base/src/ggml-quants.h" -OutFile "$dest\ggml-quants.h" }

# Verify the new enum exists in the downloaded file
Select-String -Path "$dest\ggml.h" -Pattern "GGML_TYPE_Q1_0"