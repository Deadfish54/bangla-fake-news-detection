@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set VPY=%~dp0venv\Scripts\python.exe
echo ==== waiting for the first BFN2-22 run (seeds 42-44) to finish %date% %time% > run22b_log.txt
:wait
findstr /C:"==== BFN2-22 finished" run22_log.txt >nul 2>&1 && goto go
findstr /C:"QUICK CHECK FAILED" run22_log.txt >nul 2>&1 && goto stop
timeout /t 60 /nobreak >nul
goto wait
:go
echo ==== extra seeds 45 and 46 started %date% %time% >> run22b_log.txt
"%VPY%" -u BFN2_22_body_epochs_PC.py >> run22b_log.txt 2>&1
echo ==== extra seeds finished %date% %time% exit %errorlevel% >> run22b_log.txt
goto end
:stop
echo ==== first run failed its quick check, extra seeds not started >> run22b_log.txt
:end
