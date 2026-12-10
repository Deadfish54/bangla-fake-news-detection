@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set VPY=%~dp0venv\Scripts\python.exe
echo ==== BFN2-22 quick check started %date% %time% > run22_log.txt
set BFN_FAST=1
"%VPY%" -u BFN2_22_body_epochs_PC.py >> run22_log.txt 2>&1
if errorlevel 1 (
  echo ==== QUICK CHECK FAILED - full run not started %date% %time% >> run22_log.txt
  exit /b 1
)
echo ==== quick check OK, full run started %date% %time% >> run22_log.txt
set BFN_FAST=0
"%VPY%" -u BFN2_22_body_epochs_PC.py >> run22_log.txt 2>&1
echo ==== BFN2-22 finished %date% %time% exit %errorlevel% >> run22_log.txt
