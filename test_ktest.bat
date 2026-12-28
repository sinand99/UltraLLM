@echo off
cd /d D:\dev\proj\personal\UltraLLM
bin\fnx_ktest.exe pfg > logs\test_ktest.txt 2>&1
echo [ktest pfg] fnx_ktest exit=%ERRORLEVEL%
