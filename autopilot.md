Correct way to invoke autopilot.bat: cmd /c autopilot.bat <test.bat> (NOT bare autopilot.bat, NOT cmd //c)
Use 180 seconds timeout for test_long.bat and 60 seconds for test_short.bat
Do not combine autopilot bat script with build commands or grep lines. Use them all separately!