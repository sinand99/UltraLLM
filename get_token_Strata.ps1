$port = 8080
$base = "http://127.0.0.1:$port"

# confirm the model id
Invoke-RestMethod -Uri "$base/v1/models" -Method Get | ConvertTo-Json -Depth 5

$ids = @(248045,8678,198,24342,286,4879,369,716,310,830,11553,13,
         5044,1683,15060,1472,279,3274,11,9307,1328,30800,11,2814,
         47675,25605,11,321,60445,55404,11,27224,11,321,30246,303,
         279,1534,4087,13,248046,198,248045,846,198,5834,248046,198,
         248045,74455,198,248068,198)
$ids.Count   # must be 53

$body = @{
  model       = "qwen3.8-flash-next-iq3_s"
  prompt      = $ids
  max_tokens  = 16
  temperature = 0
  logprobs    = 20
  stream      = $false
} | ConvertTo-Json -Depth 6

$r = Invoke-RestMethod -Uri "$base/v1/completions" -Method Post `
        -ContentType "application/json" -Body $body

"--- text ---"
$r.choices[0].text
"--- position 0 top-20 ---"
$lp = $r.choices[0].logprobs
$lp.tokens[0]
$lp.token_logprobs[0]
$lp.top_logprobs[0] | ConvertTo-Json -Depth 5