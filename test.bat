bin\fnx_tok.exe "%S1%" --encode probe_long\code_a.txt probe_long\code_real_ids.txt
bin\fnx_tok.exe "%S1%" --encode probe_long\code_b.txt probe_long\code_dup_ids.txt
bin\fnx_bench.exe --ngram-rate probe_long\code_real_ids.txt
echo A_EXIT=%ERRORLEVEL%
bin\fnx_bench.exe --ngram-rate probe_long\code_dup_ids.txt
echo B_EXIT=%ERRORLEVEL%
pause